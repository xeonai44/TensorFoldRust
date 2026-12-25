//! The JSON kinds a tool parameter's schema accepts, with its references and combiners resolved.
//!
//! Port of `zig/src/server/tool_kinds.zig` (271 lines). The Zig allocator
//! becomes owned values; `Kinds` is a small bit set.

use serde_json::Value;
use std::collections::HashMap;

/// The JSON kinds a schema can name.
///
/// Upstream: `Kind` (tool_kinds.zig:7).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Array,
    Object,
    Boolean,
    Integer,
    Number,
    Null,
    String,
}

impl Kind {
    fn bit(self) -> u16 {
        match self {
            Kind::Array => 1 << 0,
            Kind::Object => 1 << 1,
            Kind::Boolean => 1 << 2,
            Kind::Integer => 1 << 3,
            Kind::Number => 1 << 4,
            Kind::Null => 1 << 5,
            Kind::String => 1 << 6,
        }
    }
}

/// The kinds a schema accepts.
///
/// Upstream: `Kinds = std.EnumSet(Kind)`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Kinds {
    bits: u16,
}

impl Kinds {
    pub fn empty() -> Kinds {
        Kinds { bits: 0 }
    }

    pub fn contains(self, kind: Kind) -> bool {
        self.bits & kind.bit() != 0
    }

    pub fn count(self) -> u32 {
        self.bits.count_ones()
    }

    fn insert(&mut self, kind: Kind) {
        self.bits |= kind.bit();
        if kind == Kind::Number {
            self.bits |= Kind::Integer.bit();
        }
    }

    fn union_with(self, other: Kinds) -> Kinds {
        Kinds { bits: self.bits | other.bits }
    }

    fn intersect_with(self, other: Kinds) -> Kinds {
        Kinds { bits: self.bits & other.bits }
    }
}

/// The kind a JSON value is. Upstream: `kindOfValue` (tool_kinds.zig:17).
fn kind_of_value(v: &Value) -> Kind {
    match v {
        Value::Array(_) => Kind::Array,
        Value::Object(_) => Kind::Object,
        Value::Bool(_) => Kind::Boolean,
        Value::Number(n) => {
            if n.is_i64() || n.is_u64() {
                Kind::Integer
            } else {
                Kind::Number
            }
        }
        Value::Null => Kind::Null,
        Value::String(_) => Kind::String,
    }
}

const MAX_REF_DEPTH: usize = 32;

#[derive(Clone, Copy)]
enum Resolution {
    InProgress,
    Done(Option<Kinds>),
}

/// The kinds a schema accepts, with the references it points into resolved.
///
/// Upstream: `Resolver` (tool_kinds.zig:45).
struct Resolver<'a> {
    root: &'a Value,
    memo: HashMap<String, Resolution>,
    resolved: usize,
    depth: usize,
}

impl<'a> Resolver<'a> {
    /// The kinds the schema accepts: its own kinds and its combiners' kinds.
    fn kinds(&mut self, schema: &Value) -> Option<Kinds> {
        let own = self.own_kinds(schema);
        let combined = self.combined_kinds(schema);
        let named = intersect_kinds(own, combined)?;
        let mut result = named;
        if result.contains(Kind::Number) {
            result.insert(Kind::Integer);
        }
        Some(result)
    }

    fn own_kinds(&mut self, schema: &Value) -> Option<Kinds> {
        let obj = schema.as_object()?;
        let mut named: Option<Kinds> = None;
        named = intersect_kinds(named, type_kinds(obj.get("type")));
        if let Some(e) = obj.get("enum") {
            if let Some(items) = e.as_array() {
                named = intersect_kinds(named, value_kinds(items));
            }
        }
        if let Some(c) = obj.get("const") {
            named = intersect_kinds(named, value_kinds(std::slice::from_ref(c)));
        }
        if let Some(r) = obj.get("$ref") {
            if let Some(r) = r.as_str() {
                named = intersect_kinds(named, self.ref_kinds(r));
            }
        }
        named
    }

    fn combined_kinds(&mut self, schema: &Value) -> Option<Kinds> {
        let obj = schema.as_object()?;
        let mut named: Option<Kinds> = None;
        for key in ["oneOf", "anyOf"] {
            let Some(branches) = obj.get(key) else { continue };
            let Some(branches) = branches.as_array() else { continue };
            let mut either: Option<Kinds> = None;
            for branch in branches {
                let branch_kinds = match self.kinds(branch) {
                    Some(k) => k,
                    None => continue,
                };
                if branch_kinds.count() == 0 {
                    continue;
                }
                either = Some(match either {
                    Some(e) => e.union_with(branch_kinds),
                    None => branch_kinds,
                });
            }
            named = intersect_kinds(named, either);
        }
        if let Some(branches) = obj.get("allOf") {
            if let Some(branches) = branches.as_array() {
                let mut all: Option<Kinds> = None;
                for branch in branches {
                    let branch_kinds = match self.kinds(branch) {
                        Some(k) => k,
                        None => continue,
                    };
                    if branch_kinds.count() == 0 {
                        continue;
                    }
                    all = Some(match all {
                        Some(a) => a.intersect_with(branch_kinds),
                        None => branch_kinds,
                    });
                }
                named = intersect_kinds(named, all);
            }
        }
        named
    }

    fn ref_kinds(&mut self, reference: &str) -> Option<Kinds> {
        if self.depth >= MAX_REF_DEPTH {
            return None;
        }
        if let Some(entry) = self.memo.get(reference) {
            return match entry {
                Resolution::InProgress => None,
                Resolution::Done(found) => *found,
            };
        }
        let target = match resolve_pointer(self.root, reference) {
            Some(t) => t,
            None => {
                self.memo.insert(reference.to_string(), Resolution::Done(None));
                return None;
            }
        };
        self.memo.insert(reference.to_string(), Resolution::InProgress);
        self.resolved += 1;
        self.depth += 1;
        let found = self.kinds(&target);
        self.depth -= 1;
        self.memo.insert(reference.to_string(), Resolution::Done(found));
        found
    }
}

/// The kinds a schema accepts, with every reference it points into resolved once.
///
/// Upstream: `schemaKinds` (tool_kinds.zig:119).
pub fn schema_kinds(value: &Value, root: &Value) -> Option<Kinds> {
    let mut resolver = Resolver {
        root,
        memo: HashMap::new(),
        resolved: 0,
        depth: 0,
    };
    resolver.kinds(value)
}

/// The kinds a schema's type names: one name, or a list of them.
fn type_kinds(t: Option<&Value>) -> Option<Kinds> {
    let v = t?;
    let mut kinds = Kinds::empty();
    let mut insert = |s: &str| {
        let k = match s {
            "array" => Kind::Array,
            "object" => Kind::Object,
            "boolean" => Kind::Boolean,
            "integer" => Kind::Integer,
            "number" => Kind::Number,
            "null" => Kind::Null,
            "string" => Kind::String,
            _ => return,
        };
        kinds.insert(k);
    };
    match v {
        Value::String(s) => insert(s),
        Value::Array(items) => {
            for one in items {
                if let Some(s) = one.as_str() {
                    insert(s);
                }
            }
        }
        _ => {}
    }
    if kinds.count() > 0 {
        Some(kinds)
    } else {
        None
    }
}

/// The kinds the values of an enum or a const are.
fn value_kinds(values: &[Value]) -> Option<Kinds> {
    let mut kinds = Kinds::empty();
    for v in values {
        kinds.insert(kind_of_value(v));
    }
    if kinds.count() > 0 {
        Some(kinds)
    } else {
        None
    }
}

/// The kinds two sets share, with a set that names none constraining nothing.
fn intersect_kinds(kinds: Option<Kinds>, other: Option<Kinds>) -> Option<Kinds> {
    let o = match other {
        Some(o) => o,
        None => return kinds,
    };
    match kinds {
        Some(k) => Some(k.intersect_with(o)),
        None => Some(o),
    }
}

/// A bounded local reference chain's target; None for an external, missing or
/// recursive reference.
///
/// Upstream: `resolved` (tool_kinds.zig:154).
pub fn resolved(value: &Value, root: &Value) -> Option<Value> {
    let mut current = value.clone();
    let mut seen: Vec<String> = Vec::new();
    for _ in 0..MAX_REF_DEPTH {
        let Some(obj) = current.as_object() else {
            return Some(current);
        };
        let Some(reference) = obj.get("$ref") else {
            return Some(current);
        };
        let reference = reference.as_str()?;
        if seen.iter().any(|prior| prior == reference) {
            return None;
        }
        seen.push(reference.to_string());
        current = resolve_pointer(root, reference)?;
    }
    None
}

/// The value a local reference points at, or None when it points nowhere.
fn resolve_pointer(root: &Value, reference: &str) -> Option<Value> {
    if reference.is_empty() || !reference.starts_with('#') {
        return None;
    }
    let fragment = percent_decode(&reference[1..])?;
    if fragment.is_empty() {
        return Some(root.clone());
    }
    if !fragment.starts_with('/') {
        return None;
    }
    let mut current = root.clone();
    for token in fragment[1..].split('/') {
        let name = unescape_pointer(token)?;
        current = match &current {
            Value::Object(o) => o.get(&name)?.clone(),
            Value::Array(a) => {
                let index: usize = name.parse().ok()?;
                a.get(index)?.clone()
            }
            _ => return None,
        };
    }
    Some(current)
}

/// The text with its percent escapes decoded, or None when one is not a hex pair.
///
/// Upstream: `percentDecode` (tool_kinds.zig:187) — also used by routes.
pub fn percent_decode(text: &str) -> Option<String> {
    if !text.contains('%') {
        return Some(text.to_string());
    }
    let bytes = text.as_bytes();
    let mut out: Vec<u8> = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] != b'%' {
            out.push(bytes[i]);
            i += 1;
            continue;
        }
        if i + 2 >= bytes.len() {
            return None;
        }
        let hi = (bytes[i + 1] as char).to_digit(16)?;
        let lo = (bytes[i + 2] as char).to_digit(16)?;
        out.push((hi * 16 + lo) as u8);
        i += 3;
    }
    String::from_utf8(out).ok()
}

/// The JSON pointer token with its `~1` and `~0` unescaped, or None when a
/// tilde escapes nothing.
fn unescape_pointer(token: &str) -> Option<String> {
    if !token.contains('~') {
        return Some(token.to_string());
    }
    let bytes = token.as_bytes();
    let mut out: Vec<u8> = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] != b'~' {
            out.push(bytes[i]);
            i += 1;
            continue;
        }
        if i + 1 >= bytes.len() {
            return None;
        }
        i += 1;
        match bytes[i] {
            b'1' => out.push(b'/'),
            b'0' => out.push(b'~'),
            _ => return None,
        }
        i += 1;
    }
    String::from_utf8(out).ok()
}

/// The schema takes a value that is not a string.
///
/// Upstream: `takesJson` (tool_kinds.zig:230).
pub fn takes_json(kinds: Kinds) -> bool {
    let mut without_string = kinds;
    without_string.bits &= !Kind::String.bit();
    without_string.count() > 0
}

/// The parsed value is one the schema accepts; a string keeps the text the model wrote.
///
/// Upstream: `accepts` (tool_kinds.zig:237).
pub fn accepts(kinds: Kinds, v: &Value) -> bool {
    let kind = kind_of_value(v);
    if kind == Kind::String {
        return false;
    }
    kinds.contains(kind)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// Upstream: `tool_kinds.zig:255  test "a chain of definitions is
    /// resolved once each, not once per path"`.
    #[test]
    fn a_chain_of_definitions_is_resolved_once_each_not_once_per_path() {
        let depth = 32;
        let mut defs = String::from("\"$defs\":{");
        for i in 0..=depth {
            if i > 0 {
                defs.push(',');
            }
            defs.push_str(&format!(
                "\"D{i}\":{{\"anyOf\":[{{\"$ref\":\"#/$defs/D{}\"}},{{\"$ref\":\"#/$defs/D{}\"}}]}}",
                i + 1,
                i + 1
            ));
        }
        defs.push('}');
        let root: Value = serde_json::from_str(&format!("{{{defs}}}")).unwrap();
        let schema: Value = json!({"$ref": "#/$defs/D0"});
        let mut resolver = Resolver {
            root: &root,
            memo: HashMap::new(),
            resolved: 0,
            depth: 0,
        };
        let _ = resolver.kinds(&schema);
        assert!(resolver.resolved <= depth + 1);
        assert!(resolver.resolved > 1);
    }

    /// Port-added: percent decoding and local references.
    #[test]
    fn percent_decode_and_kinds_resolve_anyof() {
        assert_eq!(percent_decode("a%20b").as_deref(), Some("a b"));
        assert_eq!(percent_decode("%zz"), None);
        let root = json!({"$defs": {"u": {"anyOf": [{"type": "string"}, {"type": "integer"}]}}});
        let schema = json!({"$ref": "#/$defs/u"});
        let kinds = schema_kinds(&schema, &root).unwrap();
        assert!(kinds.contains(Kind::String));
        assert!(kinds.contains(Kind::Integer));
        assert!(takes_json(kinds));
        assert!(!accepts(kinds, &json!("7")));
        assert!(accepts(kinds, &json!(7)));
    }
}
