//! Template values with the Python semantics Jinja2 inherits.
//!
//! Port of `zig/src/core/template/value.zig` (480 lines) under ADR-046 (Rc
//! heap nodes) and ADR-047 (Str owns derived bytes).

pub use super::provenance::{Buffer, Cursor, Span, Str};
use super::sequence::List;
use super::unicode as uni;
use indexmap::IndexMap;
use std::borrow::Cow;
use std::cell::{Cell, RefCell};
use std::cmp::Ordering;
use std::collections::HashMap;
use std::rc::Rc;

/// A template failure; [`Rt::msg`] says why.
///
/// Upstream: `value.zig:6  pub const Error`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    TemplateError,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("template error")
    }
}

impl std::error::Error for Error {}

/// An insertion-ordered string map, as upstream's array hash map.
///
/// Upstream: `value.zig:8  pub const Map`.
pub type Map<'a> = IndexMap<String, Value<'a>>;

/// How a sequence prints: Python lists, tuples, ranges and dict views share
/// one representation.
///
/// Upstream: `value.zig:11  pub const Seq`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Seq {
    #[default]
    List,
    Tuple,
    Range,
    Items,
    Keys,
    Values,
}

impl Seq {
    fn name(self) -> &'static str {
        match self {
            Seq::List => "list",
            Seq::Tuple => "tuple",
            Seq::Range => "range",
            Seq::Items => "items",
            Seq::Keys => "keys",
            Seq::Values => "values",
        }
    }
}

/// A dict with its key provenance.
///
/// Upstream: `value.zig:15  pub const Dict`.
#[derive(Clone, Debug, Default)]
pub struct Dict<'a> {
    pub map: Map<'a>,
    pub request_keys: bool,
    pub key_provenance: HashMap<Vec<u8>, Str<'a>>,
}

/// A namespace.
///
/// Upstream: `value.zig:21  pub const Namespace`.
#[derive(Clone, Debug, Default)]
pub struct Namespace<'a> {
    pub map: RefCell<Map<'a>>,
    pub request_keys: bool,
}

/// Jinja2's Undefined: prints empty, iterates empty, fails with `msg` on
/// any other use.
///
/// Upstream: `value.zig:24  pub const Undef`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Undef {
    pub msg: String,
}

/// A generator result: its items, or the error Python would raise once
/// it is iterated.
///
/// Upstream: `value.zig:27  pub const Iter`.
#[derive(Clone, Debug)]
pub struct Iter<'a> {
    pub items: Vec<Value<'a>>,
    pub err: Option<String>,
}

/// A bound method.
///
/// Upstream: `value.zig:29  pub const Method`.
#[derive(Clone, Debug)]
pub struct Method<'a> {
    pub self_value: Value<'a>,
    pub name: String,
}

/// The built-in callables the template environment exposes.
///
/// Upstream: `value.zig:31  pub const Func`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Func {
    Range,
    Namespace,
    RaiseException,
    StrftimeNow,
    Dict,
    Cycler,
    Joiner,
    Lipsum,
}

/// A loop's context.
///
/// Upstream: `value.zig:38  pub const Loop`.
#[derive(Clone, Debug)]
pub struct Loop<'a> {
    pub items: Vec<Value<'a>>,
    pub index0: Cell<usize>,
    pub changed: RefCell<Option<Vec<Value<'a>>>>,
}

/// A macro: its arena node, the activation it closes over and its name.
///
/// Upstream: `value.zig:44  pub const Macro`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Macro {
    pub node: super::ast::MacroId,
    /// The defining activation, an index into the evaluator's activation
    /// arena.
    pub closure: usize,
    pub name: String,
}

/// A template value: scalars inline, heap nodes shared through [`Rc`].
///
/// Upstream: `value.zig:46  pub const Value`.
#[derive(Clone, Debug)]
pub enum Value<'a> {
    Missing,
    Undef(Rc<Undef>),
    None,
    Boolean(bool),
    Int(i64),
    Big(Rc<[u8]>),
    Float(f64),
    Str(Str<'a>),
    List(Rc<List<'a>>),
    Dict(Rc<Dict<'a>>),
    Ns(Rc<Namespace<'a>>),
    Macro(Rc<Macro>),
    Loop(Rc<Loop<'a>>),
    Method(Rc<Method<'a>>),
    Func(Func),
    Iter(Rc<Iter<'a>>),
}

impl<'a> Value<'a> {
    /// A string value with no request spans.
    ///
    /// Upstream: `value.zig:64  pub fn literal`.
    pub fn literal(s: &'a [u8]) -> Value<'a> {
        Value::Str(Str {
            s: Cow::Borrowed(s),
            safe: false,
            spans: Vec::new(),
        })
    }
}

#[derive(Clone, Debug, Default)]
pub struct Rt {
    pub msg: String,
    pub raised: bool,
}

impl Rt {
    /// Records `message` and returns the error.
    ///
    /// Upstream: `value.zig:74  pub fn fail`.
    pub fn fail(&mut self, message: String) -> Error {
        self.msg = message;
        Error::TemplateError
    }

    /// Upstream: `value.zig:79  pub fn undef`.
    pub fn undef<'a>(&mut self, message: String) -> Result<Value<'a>, Error> {
        Ok(Value::Undef(Rc::new(Undef { msg: message })))
    }

    /// Upstream: `value.zig:85  pub fn list`.
    pub fn list<'a>(&mut self, items: Vec<Value<'a>>, seq: Seq) -> Result<Value<'a>, Error> {
        Ok(Value::List(Rc::new(List::new(items, seq))))
    }

    /// Upstream: `value.zig:91  pub fn iter`.
    pub fn iter<'a>(&mut self, items: Vec<Value<'a>>, err: Option<String>) -> Value<'a> {
        Value::Iter(Rc::new(Iter { items, err }))
    }

    /// Upstream: `value.zig:97  pub fn tuple2`.
    pub fn tuple2<'a>(&mut self, x: Value<'a>, y: Value<'a>) -> Result<Value<'a>, Error> {
        self.list(vec![x, y], Seq::Tuple)
    }
}

/// Python's type name for the value.
///
/// Upstream: `value.zig:105  pub fn typeName`.
pub fn type_name(v: &Value<'_>) -> &'static str {
    match v {
        Value::Missing | Value::Undef(_) => "Undefined",
        Value::None => "NoneType",
        Value::Boolean(_) => "bool",
        Value::Int(_) | Value::Big(_) => "int",
        Value::Float(_) => "float",
        Value::Str(s) => {
            if s.safe {
                "Markup"
            } else {
                "str"
            }
        }
        Value::List(l) => match l.seq {
            Seq::List => "list",
            Seq::Tuple => "tuple",
            Seq::Range => "range",
            Seq::Items => "dict_items",
            Seq::Keys => "dict_keys",
            Seq::Values => "dict_values",
        },
        Value::Dict(_) => "dict",
        Value::Ns(_) => "Namespace",
        Value::Macro(_) => "Macro",
        Value::Loop(_) => "LoopContext",
        Value::Method(_) => "builtin_function_or_method",
        Value::Func(_) => "function",
        Value::Iter(_) => "generator",
    }
}

/// Whether the value is Jinja2's Undefined (or missing).
///
/// Upstream: `value.zig:131  pub fn isUndef`.
pub fn is_undef(v: &Value<'_>) -> bool {
    matches!(v, Value::Missing | Value::Undef(_))
}

/// Python truthiness.
///
/// Upstream: `value.zig:135  pub fn truthy`.
pub fn truthy(v: &Value<'_>) -> bool {
    match v {
        Value::Missing | Value::Undef(_) | Value::None => false,
        Value::Boolean(b) => *b,
        Value::Int(i) => *i != 0,
        Value::Big(_) => true,
        Value::Float(f) => *f != 0.0,
        Value::Str(s) => !s.s.is_empty(),
        Value::List(l) => l.count() > 0,
        Value::Dict(d) => !d.map.is_empty(),
        Value::Loop(l) => !l.items.is_empty(),
        Value::Ns(_) | Value::Macro(_) | Value::Method(_) | Value::Func(_) | Value::Iter(_) => true,
    }
}

/// Python len(); None where Python raises TypeError.
///
/// Upstream: `value.zig:151  pub fn len`.
pub fn len(v: &Value<'_>) -> Option<usize> {
    match v {
        Value::Missing | Value::Undef(_) => Some(0),
        Value::Str(s) => Some(uni::count(&s.s)),
        Value::List(l) => Some(l.count()),
        Value::Dict(d) => Some(d.map.len()),
        Value::Loop(l) => Some(l.items.len()),
        _ => None,
    }
}

/// A Python number: bool counts as an int.
#[derive(Clone, Copy)]
enum Num {
    Int(i64),
    Float(f64),
}

/// Upstream: `value.zig:164  fn num`.
fn num(v: &Value<'_>) -> Option<Num> {
    match v {
        Value::Boolean(b) => Some(Num::Int(i64::from(*b))),
        Value::Int(i) => Some(Num::Int(*i)),
        Value::Float(f) => Some(Num::Float(*f)),
        _ => None,
    }
}

/// Upstream: `value.zig:173  fn floatEqInt`.
fn float_eq_int(f: f64, i: i64) -> bool {
    // 2^63, the exclusive bound of i64 (upstream's 9.223372036854775808e18).
    if f != f.floor() || f.abs() >= 9.223_372_036_854_776e18 {
        return false;
    }
    f as i64 == i
}

/// Python ==; Undefined equals only Undefined, and bool compares as an int.
///
/// Upstream: `value.zig:179  pub fn eql`.
pub fn eql<'a>(x: &Value<'a>, y: &Value<'a>) -> bool {
    if is_undef(x) || is_undef(y) {
        return is_undef(x) && is_undef(y);
    }
    if let Some(a) = num(x) {
        if let Some(b) = num(y) {
            return match (a, b) {
                (Num::Int(ai), Num::Int(bi)) => ai == bi,
                (Num::Int(ai), Num::Float(bf)) => float_eq_int(bf, ai),
                (Num::Float(af), Num::Int(bi)) => float_eq_int(af, bi),
                (Num::Float(af), Num::Float(bf)) => af == bf,
            };
        }
    }
    match (x, y) {
        (Value::None, Value::None) => true,
        (Value::Big(a), Value::Big(b)) => a.as_ref() == b.as_ref(),
        (Value::Str(a), Value::Str(b)) => a.s == b.s,
        (Value::List(a), Value::List(b)) => seq_eql(a, b),
        (Value::Dict(a), Value::Dict(b)) => dict_eql(&a.map, &b.map),
        (Value::Ns(a), Value::Ns(b)) => Rc::ptr_eq(a, b),
        (Value::Macro(a), Value::Macro(b)) => Rc::ptr_eq(a, b),
        (Value::Loop(a), Value::Loop(b)) => Rc::ptr_eq(a, b),
        (Value::Method(a), Value::Method(b)) => Rc::ptr_eq(a, b),
        (Value::Func(a), Value::Func(b)) => a == b,
        (Value::Iter(a), Value::Iter(b)) => Rc::ptr_eq(a, b),
        _ => false,
    }
}

/// Upstream: `value.zig:207  fn seqEql`.
fn seq_eql<'a>(a: &List<'a>, b: &List<'a>) -> bool {
    fn kind(s: Seq) -> u8 {
        match s {
            Seq::List => 0,
            Seq::Tuple => 1,
            Seq::Range => 2,
            Seq::Items | Seq::Keys | Seq::Values => 3,
        }
    }
    if kind(a.seq) != kind(b.seq) || a.count() != b.count() {
        return false;
    }
    (0..a.count()).all(|i| eql(&a.at(i), &b.at(i)))
}

/// Upstream: `value.zig:223  fn dictEql`.
fn dict_eql<'a>(a: &Map<'a>, b: &Map<'a>) -> bool {
    if a.len() != b.len() {
        return false;
    }
    a.iter()
        .all(|(k, v)| b.get(k).is_some_and(|other| eql(v, other)))
}

/// Python ordering for <, <=, >, >= and sorting; None means unordered (NaN),
/// mismatched types raise TypeError.
///
/// Upstream: `value.zig:234  pub fn order`.
pub fn order<'a>(
    rt: &mut Rt,
    op: &str,
    x: &Value<'a>,
    y: &Value<'a>,
) -> Result<Option<Ordering>, Error> {
    if is_undef(x) || is_undef(y) {
        let v = if is_undef(x) { x } else { y };
        return Err(rt.fail(undef_msg(v).to_string()));
    }
    if let Some(a) = num(x) {
        if let Some(b) = num(y) {
            if let (Num::Int(ai), Num::Int(bi)) = (a, b) {
                return Ok(Some(ai.cmp(&bi)));
            }
            let af = match a {
                Num::Int(i) => i as f64,
                Num::Float(f) => f,
            };
            let bf = match b {
                Num::Int(i) => i as f64,
                Num::Float(f) => f,
            };
            if af.is_nan() || bf.is_nan() {
                return Ok(None);
            }
            return Ok(af.partial_cmp(&bf));
        }
    }
    if let (Value::Str(a), Value::Str(b)) = (x, y) {
        return Ok(Some(a.s.as_ref().cmp(b.s.as_ref())));
    }
    if let (Value::List(a), Value::List(b)) = (x, y) {
        if a.seq == b.seq && (a.seq == Seq::List || a.seq == Seq::Tuple) {
            let a_items = a.values();
            let b_items = b.values();
            for (p, q) in a_items.iter().zip(b_items.iter()) {
                if !eql(p, q) {
                    return order(rt, op, p, q);
                }
            }
            return Ok(Some(a_items.len().cmp(&b_items.len())));
        }
    }
    Err(rt.fail(format!(
        "'{op}' not supported between instances of '{}' and '{}'",
        type_name(x),
        type_name(y)
    )))
}

/// The message an Undefined carries, or the plain one.
///
/// Upstream: `value.zig:259  pub fn undefMsg`.
pub fn undef_msg<'v>(v: &'v Value<'_>) -> &'v str {
    match v {
        Value::Undef(u) => &u.msg,
        _ => "undefined value",
    }
}

/// Python's float repr: shortest round-trip digits, fixed notation for
/// exponents -4 to 15.
///
/// Upstream: `value.zig:267  pub fn writeFloat`.
pub fn write_float(out: &mut Vec<u8>, f: f64, json: bool) {
    if f.is_nan() {
        out.extend_from_slice(if json { b"NaN" } else { b"nan" });
        return;
    }
    if f.is_infinite() {
        let text = if f > 0.0 {
            if json { "Infinity" } else { "inf" }
        } else if json {
            "-Infinity"
        } else {
            "-inf"
        };
        out.extend_from_slice(text.as_bytes());
        return;
    }
    if f == 0.0 {
        out.extend_from_slice(if f.is_sign_negative() {
            b"-0.0"
        } else {
            b"0.0"
        });
        return;
    }
    // Rust's LowerExp renders the same shortest round-trip digits as Zig's
    // scientific float renderer.
    let sci = format!("{f:e}");
    let e = sci.find('e').expect("scientific notation");
    let exp: i32 = sci[e + 1..].parse().expect("an exponent");
    let mut digits: Vec<u8> = Vec::with_capacity(e);
    let mut neg = false;
    for c in sci[..e].bytes() {
        match c {
            b'-' => neg = true,
            b'0'..=b'9' => digits.push(c),
            _ => {}
        }
    }
    let point = exp + 1;
    if neg {
        out.push(b'-');
    }
    if point > -4 && point <= 16 {
        if point <= 0 {
            out.extend_from_slice(b"0.");
            out.extend(std::iter::repeat_n(b'0', (-point) as usize));
            out.extend_from_slice(&digits);
        } else if point as usize >= digits.len() {
            out.extend_from_slice(&digits);
            out.extend(std::iter::repeat_n(b'0', point as usize - digits.len()));
            out.extend_from_slice(b".0");
        } else {
            let point = point as usize;
            out.extend_from_slice(&digits[..point]);
            out.push(b'.');
            out.extend_from_slice(&digits[point..]);
        }
        return;
    }
    out.push(digits[0]);
    if digits.len() > 1 {
        out.push(b'.');
        out.extend_from_slice(&digits[1..]);
    }
    out.extend_from_slice(
        format!("e{}{:02}", if exp < 0 { '-' } else { '+' }, exp.abs()).as_bytes(),
    );
}

/// Python str(); values whose str() embeds a memory address are refused.
///
/// Upstream: `value.zig:314  pub fn toStr`.
pub fn to_str<'a>(rt: &mut Rt, v: &Value<'a>) -> Result<Cow<'a, [u8]>, Error> {
    match v {
        Value::Missing | Value::Undef(_) => Ok(Cow::Borrowed(b"")),
        Value::Str(s) => Ok(s.s.clone()),
        _ => {
            let mut out = Vec::new();
            write(rt, &mut out, v, false)?;
            Ok(Cow::Owned(out))
        }
    }
}

/// String conversion preserves exact strings and conservatively marks container
/// representations.
///
/// Upstream: `value.zig:327  pub fn asStr`.
pub fn as_str<'a>(rt: &mut Rt, x: &Value<'a>) -> Result<Str<'a>, Error> {
    if let Value::Str(s) = x {
        return Ok(s.clone());
    }
    let text = to_str(rt, x)?;
    Ok(Str::derived(text, has_request(x)))
}

/// Whether a value's text carries request provenance.
///
/// Upstream: `value.zig:332  pub fn hasRequest`.
pub fn has_request(x: &Value<'_>) -> bool {
    request_at(x, 0)
}

/// Upstream: `value.zig:336  fn requestAt`.
fn request_at(x: &Value<'_>, depth: usize) -> bool {
    if depth >= 1000 {
        return true;
    }
    match x {
        Value::Str(s) => !s.spans.is_empty(),
        Value::Dict(d) => {
            (d.request_keys && d.map.keys().any(|name| !name.is_empty()))
                || !d.key_provenance.is_empty()
                || d.map.values().any(|item| request_at(item, depth + 1))
        }
        Value::Ns(n) => n.request_keys || n.map.borrow().values().any(|item| request_at(item, depth + 1)),
        Value::List(l) => (0..l.count()).any(|i| request_at(&l.at(i), depth + 1)),
        Value::Iter(it) => it.items.iter().any(|item| request_at(item, depth + 1)),
        _ => false,
    }
}

/// A dictionary key as a value, carrying the dict's key provenance.
///
/// Upstream: `value.zig:358  pub fn key`. Upstream allocates the derived
/// string in the render arena; Rust owns it (ADR-047), so the allocator and
/// its error have no counterpart here.
pub fn key<'a>(d: &Dict<'a>, text: &[u8]) -> Value<'a> {
    if let Some(s) = d.key_provenance.get(text) {
        return Value::Str(s.clone());
    }
    Value::Str(Str::derived(Cow::Owned(text.to_vec()), d.request_keys))
}

/// Python repr().
///
/// Upstream: `value.zig:363  pub fn repr`.
pub fn repr(rt: &mut Rt, v: &Value<'_>) -> Result<Vec<u8>, Error> {
    let mut out = Vec::new();
    write(rt, &mut out, v, true)?;
    Ok(out)
}

/// Upstream: `value.zig:369  fn writeQuoted`.
fn write_quoted(out: &mut Vec<u8>, s: &[u8]) {
    let quote = if s.contains(&b'\'') && !s.contains(&b'"') {
        b'"'
    } else {
        b'\''
    };
    out.push(quote);
    let mut i = 0;
    while i < s.len() {
        let start = i;
        let cp = uni::next(s, &mut i);
        let ch = char::from_u32(cp).unwrap_or(char::REPLACEMENT_CHARACTER);
        match ch {
            '\\' => out.extend_from_slice(b"\\\\"),
            '\n' => out.extend_from_slice(b"\\n"),
            '\r' => out.extend_from_slice(b"\\r"),
            '\t' => out.extend_from_slice(b"\\t"),
            _ => {
                if ch == char::from(quote) {
                    out.push(b'\\');
                    out.push(quote);
                } else if cp < 0x20 || cp == 0x7F {
                    out.extend_from_slice(format!("\\x{cp:02x}").as_bytes());
                } else if cp < 0x80 || uni::is_printable(cp) {
                    out.extend_from_slice(&s[start..i]);
                } else if cp < 0x100 {
                    out.extend_from_slice(format!("\\x{cp:02x}").as_bytes());
                } else if cp < 0x10000 {
                    out.extend_from_slice(format!("\\u{cp:04x}").as_bytes());
                } else {
                    out.extend_from_slice(format!("\\U{cp:08x}").as_bytes());
                }
            }
        }
    }
    out.push(quote);
}

/// Upstream: `value.zig:397  fn writeItems`.
fn write_items(rt: &mut Rt, out: &mut Vec<u8>, items: &[Value<'_>]) -> Result<(), Error> {
    for (i, item) in items.iter().enumerate() {
        if i > 0 {
            out.extend_from_slice(b", ");
        }
        write(rt, out, item, true)?;
    }
    Ok(())
}

/// Upstream: `value.zig:404  fn writeMap`.
fn write_map(rt: &mut Rt, out: &mut Vec<u8>, map: &Map<'_>) -> Result<(), Error> {
    out.push(b'{');
    for (i, (k, v)) in map.iter().enumerate() {
        if i > 0 {
            out.extend_from_slice(b", ");
        }
        write_quoted(out, k.as_bytes());
        out.extend_from_slice(b": ");
        write(rt, out, v, true)?;
    }
    out.push(b'}');
    Ok(())
}

/// Upstream: `value.zig:418  fn write`.
fn write(rt: &mut Rt, out: &mut Vec<u8>, v: &Value<'_>, quoted: bool) -> Result<(), Error> {
    match v {
        Value::Missing | Value::Undef(_) => {
            if quoted {
                out.extend_from_slice(b"Undefined");
            }
        }
        Value::None => out.extend_from_slice(b"None"),
        Value::Boolean(b) => out.extend_from_slice(if *b { b"True" } else { b"False" }),
        Value::Int(i) => out.extend_from_slice(i.to_string().as_bytes()),
        Value::Big(s) => out.extend_from_slice(s),
        Value::Float(f) => write_float(out, *f, false),
        Value::Str(s) => {
            if !quoted {
                out.extend_from_slice(&s.s);
            } else if s.safe {
                out.extend_from_slice(b"Markup(");
                write_quoted(out, &s.s);
                out.push(b')');
            } else {
                write_quoted(out, &s.s);
            }
        }
        Value::List(l) => match l.seq {
            Seq::List => {
                out.push(b'[');
                write_items(rt, out, &l.values())?;
                out.push(b']');
            }
            Seq::Tuple => {
                out.push(b'(');
                write_items(rt, out, &l.values())?;
                if l.count() == 1 {
                    out.push(b',');
                }
                out.push(b')');
            }
            Seq::Range => {
                let [start, end, step] = l.range;
                if step == 1 {
                    out.extend_from_slice(format!("range({start}, {end})").as_bytes());
                } else {
                    out.extend_from_slice(format!("range({start}, {end}, {step})").as_bytes());
                }
            }
            Seq::Items | Seq::Keys | Seq::Values => {
                out.extend_from_slice(format!("dict_{}([", l.seq.name()).as_bytes());
                write_items(rt, out, &l.values())?;
                out.extend_from_slice(b"])");
            }
        },
        Value::Dict(d) => write_map(rt, out, &d.map)?,
        Value::Ns(n) => {
            out.extend_from_slice(b"<Namespace ");
            write_map(rt, out, &n.map.borrow())?;
            out.push(b'>');
        }
        Value::Macro(m) => {
            out.extend_from_slice(b"<Macro ");
            write_quoted(out, m.name.as_bytes());
            out.push(b'>');
        }
        Value::Loop(l) => {
            out.extend_from_slice(
                format!("<LoopContext {}/{}>", l.index0.get() + 1, l.items.len()).as_bytes(),
            );
        }
        Value::Method(_) | Value::Func(_) | Value::Iter(_) => {
            return Err(rt.fail(format!("printing a {} is not supported", type_name(v))));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `value.zig:467  test "python float repr"`.
    #[test]
    fn python_float_repr() {
        let cases: &[(f64, &str)] = &[
            (1.0, "1.0"),
            (100.0, "100.0"),
            (1e16, "1e+16"),
            (1e15, "1000000000000000.0"),
            (1.5e-5, "1.5e-05"),
            (0.0001, "0.0001"),
            (123.456, "123.456"),
            (-0.5, "-0.5"),
            (1e22, "1e+22"),
            (5e-324, "5e-324"),
            (-0.0, "-0.0"),
            (0.1, "0.1"),
            (1.2345678901234568e17, "1.2345678901234568e+17"),
        ];
        for &(f, want) in cases {
            let mut out = Vec::new();
            write_float(&mut out, f, false);
            assert_eq!(String::from_utf8(out).unwrap(), want, "{f}");
        }
    }

    /// Upstream has no walk beyond the float repr; this one pins the Python
    /// semantics: truth, length, equality (identity for heap nodes), order and
    /// the str/repr renderings.
    #[test]
    fn python_semantics_hold() {
        let mut rt = Rt::default();
        assert!(eql(&Value::Boolean(true), &Value::Int(1)));
        assert!(eql(&Value::Int(1), &Value::Float(1.0)));
        assert!(!eql(&Value::Float(f64::NAN), &Value::Float(f64::NAN)));
        let undefined = Value::Undef(Rc::new(Undef { msg: "x".into() }));
        assert!(eql(&Value::Missing, &undefined));
        assert!(truthy(&Value::Float(f64::NAN)));
        assert!(!truthy(&Value::Int(0)));
        assert!(!truthy(&Value::Float(0.0)));
        assert_eq!(len(&Value::Missing), Some(0));
        assert_eq!(len(&Value::Int(1)), None);
        assert_eq!(len(&Value::literal("hé".as_bytes())), Some(2));

        let a = rt
            .list(vec![Value::Int(1), Value::Int(2)], Seq::List)
            .unwrap();
        let b = rt
            .list(vec![Value::Int(1), Value::Int(2)], Seq::List)
            .unwrap();
        let c = rt
            .list(vec![Value::Int(1), Value::Int(2)], Seq::Tuple)
            .unwrap();
        assert!(eql(&a, &b), "equal lists compare by items");
        assert!(!eql(&a, &c), "a list and a tuple differ");

        assert_eq!(
            order(&mut rt, "<", &Value::Int(1), &Value::Int(2)).unwrap(),
            Some(Ordering::Less)
        );
        assert_eq!(
            order(&mut rt, "<", &Value::Float(f64::NAN), &Value::Int(1)).unwrap(),
            None
        );
        let d = rt
            .list(vec![Value::Int(1), Value::Int(3)], Seq::List)
            .unwrap();
        assert_eq!(order(&mut rt, "<", &a, &d).unwrap(), Some(Ordering::Less));
        assert!(order(&mut rt, "<", &undefined, &Value::Int(1)).is_err());
        assert_eq!(rt.msg, "x");
        assert!(order(&mut rt, "<", &Value::Int(1), &Value::literal(b"x")).is_err());
        assert_eq!(
            rt.msg,
            "'<' not supported between instances of 'int' and 'str'"
        );

        assert_eq!(
            String::from_utf8(repr(&mut rt, &Value::literal(b"a'b")).unwrap()).unwrap(),
            "\"a'b\""
        );
        assert_eq!(
            String::from_utf8(repr(&mut rt, &Value::Boolean(true)).unwrap()).unwrap(),
            "True"
        );
        let one = rt.list(vec![Value::Int(7)], Seq::Tuple).unwrap();
        assert_eq!(
            String::from_utf8(repr(&mut rt, &one).unwrap()).unwrap(),
            "(7,)"
        );
        let range = Value::List(Rc::new(List::range(Vec::new(), 1, 5, 2)));
        assert_eq!(
            String::from_utf8(repr(&mut rt, &range).unwrap()).unwrap(),
            "range(1, 5, 2)"
        );
        let method = Value::Method(Rc::new(Method {
            self_value: Value::None,
            name: "items".into(),
        }));
        assert!(repr(&mut rt, &method).is_err());
        assert_eq!(
            rt.msg,
            "printing a builtin_function_or_method is not supported"
        );
    }

    /// Upstream has no walk for provenance in values; this one pins that
    /// request spans survive conversion into containers and that dict keys
    /// read their recorded provenance.
    #[test]
    fn request_provenance_travels_through_values() {
        let mut rt = Rt::default();
        let text = b"hello";
        let request = Value::Str(Str::request(text));
        assert!(has_request(&request));
        let list = rt.list(vec![request], Seq::List).unwrap();
        assert!(has_request(&list));
        let derived = as_str(&mut rt, &list).unwrap();
        assert_eq!(derived.spans, [[0, derived.s.len()]]);
        assert!(!has_request(&Value::Int(1)));

        let mut d = Dict::default();
        d.map.insert("name".into(), Value::Int(1));
        d.key_provenance
            .insert(b"name".to_vec(), Str::request(b"name"));
        match key(&d, b"name") {
            Value::Str(s) => assert_eq!(s.spans, [[0, 4]]),
            _ => panic!("a string key"),
        }
        d.request_keys = true;
        match key(&d, b"other") {
            Value::Str(s) => assert_eq!(s.spans, [[0, 5]]),
            _ => panic!("a string key"),
        }
    }
}
