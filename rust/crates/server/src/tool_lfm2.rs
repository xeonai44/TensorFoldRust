//! LFM2's Pythonic tool calls (`<|tool_call_start|>[name(key=value)]<|tool_call_end|>`)
//! rewritten as DSML.
//!
//! Port of `zig/src/server/tool_lfm2.zig` (582 lines). The Zig allocator
//! parameters become owned strings and maps; the JSON helpers stay the port's
//! Python-flavoured `serde_json` shapes.

use crate::json_write::{self, Options};
use crate::reply_code::{Scanner, Status};
use crate::reply_text::{find_tag, is_space_byte, py_rstrip};
use crate::tool_kinds;
use crate::tool_params;
use crate::tool_schema;
use serde_json::{Map, Value};
use std::collections::HashMap;

/// Upstream: `open = reply_text.calls[3][0]`.
pub const OPEN: &str = "<|tool_call_start|>";
/// Upstream: `close = reply_text.calls[3][1]`.
pub const CLOSE: &str = "<|tool_call_end|>";
const DSML_OPEN: &str = "<\u{ff5c}DSML\u{ff5c}tool_calls>";
const DSML_CLOSE: &str = "</\u{ff5c}DSML\u{ff5c}tool_calls>";

/// One tool's parameter properties and the root its references point into.
#[derive(Clone)]
struct Tool {
    properties: Map<String, Value>,
    root: Value,
}

/// Each offered tool's parameter schemas by lowercase name.
/// Upstream: `tool_params.schemas` shape (the properties are kept, with the root).
type Schemas = HashMap<String, Tool>;

/// Upstream tool_specs' `toolName` (name of the function, else the tool).
fn tool_name(tool: &Value) -> String {
    crate::tool_specs::tool_name(tool)
}

fn schemas(tools: &[Value]) -> Schemas {
    let mut out = Schemas::new();
    for tool in tools {
        let Some(obj) = tool.as_object() else { continue };
        let function = match obj.get("function") {
            Some(Value::Object(f)) => Value::Object(f.clone()),
            _ => Value::Object(obj.clone()),
        };
        let fobj = function.as_object().expect("object");
        let mut parameters = Value::Object(Map::new());
        if let Some(p) = fobj.get("parameters") {
            if crate::pyrepr::truthy(p) {
                parameters = p.clone();
            }
        }
        if !crate::pyrepr::truthy(&parameters) {
            if let Some(p) = fobj.get("input_schema") {
                if crate::pyrepr::truthy(p) {
                    parameters = p.clone();
                }
            }
        }
        let mut properties = Map::new();
        if let Some(Value::Object(pobj)) = Some(&parameters) {
            if let Some(p) = pobj.get("properties") {
                if crate::pyrepr::truthy(p) {
                    if let Value::Object(props) = p {
                        for (k, v) in props {
                            if v.is_object() {
                                properties.insert(k.clone(), v.clone());
                            }
                        }
                    }
                }
            }
        }
        let name = tool_name(tool).to_ascii_lowercase();
        out.insert(name, Tool { properties, root: parameters });
    }
    out
}

fn schema_of(schemas: &Schemas, name: &str, key: &str) -> (Value, Value) {
    let lower = name.to_ascii_lowercase();
    match schemas.get(&lower) {
        Some(tool) => {
            let value = tool
                .properties
                .get(key)
                .cloned()
                .unwrap_or_else(|| Value::Object(Map::new()));
            (value, tool.root.clone())
        }
        None => (Value::Object(Map::new()), Value::Object(Map::new())),
    }
}

/// `text` with each complete block of offered calls as DSML; while streaming
/// (not `finished`) each call as it ends.
///
/// Upstream: `dsml` (tool_lfm2.zig:15).
pub fn dsml(text: &str, tools: &[Value], finished: bool) -> String {
    if tools.is_empty() {
        return text.to_string();
    }
    let Some(mut at) = find_tag(text, 0, OPEN) else {
        return text.to_string();
    };
    let schemas = schemas(tools);
    let mut out = String::new();
    let mut pos = 0usize;
    let mut end = text.len();
    let mut rewrote = false;
    let mut code = Scanner::default();
    loop {
        match code.check(text.as_bytes(), at, finished) {
            Status::Skip(to) => {
                match find_tag(text, to, OPEN) {
                    Some(next) => {
                        at = next;
                        continue;
                    }
                    None => break,
                }
            }
            Status::Pending => {
                end = at;
                break;
            }
            Status::Outside => {}
        }
        let Some(e) = find_tag(text, at + OPEN.len(), CLOSE) else {
            if !finished {
                end = at;
                let early = calls(&text[at + OPEN.len()..], &schemas);
                if !early.list.is_empty() {
                    out.push_str(&text[pos..at]);
                    each(&mut out, &early.list);
                    pos = at;
                    rewrote = true;
                }
            }
            break;
        };
        let found = calls(&text[at + OPEN.len()..e], &schemas);
        if found.whole || (!finished && !found.list.is_empty()) {
            out.push_str(&text[pos..at]);
            if finished {
                all(&mut out, &found.list);
            } else {
                each(&mut out, &found.list);
            }
            pos = e + CLOSE.len();
            rewrote = true;
        } else if let Some(n) = text[at + OPEN.len()..e].find(OPEN) {
            let next = at + OPEN.len() + n;
            code.jump_to(next);
            at = next;
            continue;
        }
        code.jump_to(e + CLOSE.len());
        match find_tag(text, e + CLOSE.len(), OPEN) {
            Some(next) => at = next,
            None => break,
        }
    }
    if !rewrote {
        return text[..end].to_string();
    }
    out.push_str(&text[pos..end]);
    out
}

fn all(out: &mut String, invokes: &[String]) {
    out.push_str(DSML_OPEN);
    for one in invokes {
        out.push_str(one);
    }
    out.push('\n');
    out.push_str(DSML_CLOSE);
}

fn each(out: &mut String, invokes: &[String]) {
    for one in invokes {
        all(out, std::slice::from_ref(one));
    }
}

struct Calls {
    list: Vec<String>,
    whole: bool,
}

/// The offered calls of a block's body that are complete, in order, however
/// much of the body has been written.
fn calls(body: &str, schemas: &Schemas) -> Calls {
    let mut found = Calls {
        list: Vec::new(),
        whole: false,
    };
    let markup = body
        .find("\u{ff5c}DSML\u{ff5c}")
        .unwrap_or(body.len() + 1);
    let mut p = Scanner2 { s: body.as_bytes(), i: 0 };
    if !p.eat(b'[') {
        return found;
    }
    p.space();
    let listed = if p.i < p.s.len() && p.s[p.i] == b'{' {
        json_calls(&mut found.list, &mut p, schemas, markup)
    } else {
        python_calls(&mut found.list, &mut p, schemas, markup)
    };
    found.whole = listed && markup > body.len();
    found
}

fn python_calls(list: &mut Vec<String>, p: &mut Scanner2<'_>, schemas: &Schemas, markup: usize) -> bool {
    loop {
        let name = p.name();
        if name.is_empty() || !p.eat(b'(') {
            return false;
        }
        let lower = name.to_ascii_lowercase();
        let Some(tool) = schemas.get(&lower) else {
            return false;
        };
        let order: Vec<String> = tool.properties.keys().cloned().collect();
        let Some(args) = arguments(p, schemas, name, &order) else {
            return false;
        };
        if !tool_schema::valid(&Value::Object(args.clone()), &tool.root) {
            return false;
        }
        if p.i <= markup {
            push(list, name, &args);
        }
        if p.eat(b',') {
            continue;
        }
        if p.eat(b']') {
            break;
        }
        return false;
    }
    p.space();
    p.i == p.s.len()
}

fn push(list: &mut Vec<String>, name: &str, args: &Map<String, Value>) {
    let mut out = String::new();
    invoke(&mut out, name, args);
    list.push(out);
}

fn invoke(out: &mut String, name: &str, args: &Map<String, Value>) {
    out.push_str("\n<\u{ff5c}DSML\u{ff5c}invoke name=\"");
    out.push_str(name);
    out.push_str("\">");
    for (k, v) in args {
        if let Value::String(s) = v {
            out.push_str("<\u{ff5c}DSML\u{ff5c}parameter name=\"");
            out.push_str(k);
            out.push_str("\" string=\"true\">");
            out.push_str(s);
            out.push_str("</\u{ff5c}DSML\u{ff5c}parameter>");
        } else {
            let spelled = json_write::dumps_with(
                v,
                &Options {
                    ascii: false,
                    compact: false,
                },
            );
            out.push_str("<\u{ff5c}DSML\u{ff5c}parameter name=\"");
            out.push_str(k);
            out.push_str("\" string=\"false\">");
            out.push_str(&spelled);
            out.push_str("</\u{ff5c}DSML\u{ff5c}parameter>");
        }
    }
    out.push_str("</\u{ff5c}DSML\u{ff5c}invoke>");
}

/// A JSON list of `{"name", "arguments"}` calls (`parameters` for
/// `arguments`, or a JSON string of them) as invokes.
fn json_calls(
    list: &mut Vec<String>,
    p: &mut Scanner2<'_>,
    schemas: &Schemas,
    markup: usize,
) -> bool {
    let whole = p.s;
    let Some(text) = std::str::from_utf8(whole).ok() else {
        return false;
    };
    if !tool_params::finite_json(text) {
        return false;
    }
    for &c in &p.s[0..p.i] {
        if c != b'[' && !Scanner2::json_blank(c) {
            return false;
        }
    }
    loop {
        p.json_space();
        let Some(obj_text) = p.object() else {
            return false;
        };
        let Ok(call) = serde_json::from_str::<Value>(obj_text) else {
            return false;
        };
        let Some(name) = call.get("name") else {
            return false;
        };
        let Some(name_str) = name.as_str() else {
            return false;
        };
        if name_str.is_empty() {
            return false;
        }
        let lower = name_str.to_ascii_lowercase();
        let Some(tool) = schemas.get(&lower) else {
            return false;
        };
        let mut given = call
            .get("arguments")
            .or_else(|| call.get("parameters"))
            .cloned()
            .unwrap_or_else(|| Value::Object(Map::new()));
        if let Value::String(s) = &given {
            given = match serde_json::from_str::<Value>(s) {
                Ok(v) => v,
                Err(_) => return false,
            };
        }
        let Value::Object(given_obj) = &given else {
            return false;
        };
        let mut args = Map::new();
        for (k, v) in given_obj {
            if k.contains('"') || !tool_params::finite_decoded(v) {
                return false;
            }
            let raw = json_write::dumps_with(
                v,
                &Options {
                    ascii: false,
                    compact: false,
                },
            );
            let (schema, root) = schema_of(schemas, name_str, k);
            let coerced = coerce(v, &raw, &schema, &root);
            args.insert(k.clone(), coerced);
        }
        if !tool_schema::valid(&Value::Object(args.clone()), &tool.root) {
            return false;
        }
        if p.i <= markup {
            push(list, name_str, &args);
        }
        p.json_space();
        if p.take(b',') {
            continue;
        }
        if p.take(b']') {
            break;
        }
        return false;
    }
    p.json_space();
    p.i == p.s.len()
}

/// A call's arguments up to its `)`, positionals named in schema property
/// order; None if Python would refuse them.
fn arguments(
    p: &mut Scanner2<'_>,
    schemas: &Schemas,
    name: &str,
    order: &[String],
) -> Option<Map<String, Value>> {
    let mut args = Map::new();
    let mut keyword = false;
    let mut positional = 0usize;
    if p.eat(b')') {
        return Some(args);
    }
    loop {
        let named = p.keyword();
        if named.is_none() && (keyword || positional >= order.len()) {
            return None;
        }
        keyword = named.is_some();
        let key: String = match &named {
            Some(k) => k.clone(),
            None => {
                positional += 1;
                order[positional - 1].clone()
            }
        };
        if key.contains('"') || args.contains_key(&key) {
            return None;
        }
        let raw = p.value()?;
        let value = literal(&raw)?;
        let (schema, root) = schema_of(schemas, name, &key);
        let coerced = coerce(&value, &raw, &schema, &root);
        args.insert(key, coerced);
        if p.eat(b',') {
            if p.eat(b')') {
                return Some(args);
            }
            continue;
        }
        if p.eat(b')') {
            return Some(args);
        }
        return None;
    }
}

/// A value as JSON spells it, else as Python does.
fn literal(raw: &str) -> Option<Value> {
    if let Ok(v) = serde_json::from_str::<Value>(raw) {
        return if tool_params::finite_json(raw) && tool_params::finite_decoded(&v) {
            Some(v)
        } else {
            None
        };
    }
    let v = tool_params::python_literal(raw)?;
    if tool_params::finite(&v) {
        Some(v)
    } else {
        None
    }
}

/// The kinds' JSON decoder (upstream `tool_params.decode` with a union-aware
/// `Schema`): the text as JSON, then the closed form, then Python's spelling.
fn decode_with(value: &str, schema: &Value, root: &Value, python: bool) -> Value {
    let Some(kinds) = tool_kinds::schema_kinds(schema, root) else {
        return Value::String(value.to_string());
    };
    if !tool_kinds::takes_json(kinds) {
        return Value::String(value.to_string());
    }
    let closed = if kinds.contains(tool_kinds::Kind::Array) || kinds.contains(tool_kinds::Kind::Object) {
        tool_params::closed_json(value)
    } else {
        None
    };
    for candidate in [Some(value.to_string()), closed] {
        let Some(text) = candidate else { continue };
        if !tool_params::finite_json(&text) {
            continue;
        }
        let Ok(parsed) = serde_json::from_str::<Value>(&text) else {
            continue;
        };
        if !tool_params::finite_decoded(&parsed) {
            continue;
        }
        return if tool_kinds::accepts(kinds, &parsed) {
            parsed
        } else {
            Value::String(value.to_string())
        };
    }
    if !python {
        return Value::String(value.to_string());
    }
    let Some(parsed) = tool_params::python_literal(value) else {
        return Value::String(value.to_string());
    };
    if !tool_params::finite(&parsed) {
        return Value::String(value.to_string());
    }
    if tool_kinds::accepts(kinds, &parsed) {
        parsed
    } else {
        Value::String(value.to_string())
    }
}

/// A value the schema does not take, read as the type it names: "4" as 4,
/// 4.0 as 4, 1 as true, 123 as "123".
fn coerce(v: &Value, raw: &str, schema: &Value, root: &Value) -> Value {
    let Some(kinds) = tool_kinds::schema_kinds(schema, root) else {
        return v.clone();
    };
    match v {
        Value::String(s) => {
            if kinds.contains(tool_kinds::Kind::String) {
                v.clone()
            } else {
                decode_with(s, schema, root, true)
            }
        }
        Value::Number(n) => {
            if !n.is_f64() {
                // JSON integer: accepts integer/number, string spells raw, 0/1 as bool
                if tool_kinds::accepts(kinds, v) {
                    return v.clone();
                }
                if kinds.contains(tool_kinds::Kind::String) {
                    return Value::String(raw.to_string());
                }
                if kinds.contains(tool_kinds::Kind::Boolean) {
                    if let Some(i) = n.as_i64() {
                        if i == 0 || i == 1 {
                            return Value::Bool(i == 1);
                        }
                    }
                }
                return v.clone();
            }
            if tool_kinds::accepts(kinds, v) {
                return v.clone();
            }
            if kinds.contains(tool_kinds::Kind::String) {
                return Value::String(raw.to_string());
            }
            let f = n.as_f64().unwrap_or(f64::NAN);
            if kinds.contains(tool_kinds::Kind::Integer)
                && f.trunc() == f
                && f.abs() < 1e15
            {
                return Value::from(f as i64);
            }
            // a float with the boolean kind coerces only through accepts (negative upstream)
            v.clone()
        }
        Value::Bool(b) => {
            if tool_kinds::accepts(kinds, v) {
                return v.clone();
            }
            if kinds.contains(tool_kinds::Kind::String) {
                return Value::String(raw.to_string());
            }
            // bool 1/0 as integer? upstream only coerces int->bool and float->int
            let _ = b;
            v.clone()
        }
        _ => v.clone(),
    }
}

/// The block's text, read left to right; every reader skips the blanks before what it reads.
struct Scanner2<'a> {
    s: &'a [u8],
    i: usize,
}

impl<'a> Scanner2<'a> {
    fn space(&mut self) {
        while self.i < self.s.len() && is_space_byte(self.s[self.i]) {
            self.i += 1;
        }
    }

    fn json_blank(c: u8) -> bool {
        matches!(c, b' ' | b'\t' | b'\n' | b'\r')
    }

    fn json_space(&mut self) {
        while self.i < self.s.len() && Self::json_blank(self.s[self.i]) {
            self.i += 1;
        }
    }

    fn take(&mut self, c: u8) -> bool {
        if self.i >= self.s.len() || self.s[self.i] != c {
            return false;
        }
        self.i += 1;
        true
    }

    /// The `{...}` at the cursor, braces matched outside strings, consumed;
    /// None when absent or not yet closed.
    fn object(&mut self) -> Option<&'a str> {
        let start = self.i;
        if start >= self.s.len() || self.s[start] != b'{' {
            return None;
        }
        let mut depth: usize = 0;
        let mut j = start;
        while j < self.s.len() {
            match self.s[j] {
                b'"' => {
                    j += 1;
                    while j < self.s.len() && self.s[j] != b'"' {
                        j += if self.s[j] == b'\\' { 2 } else { 1 };
                    }
                }
                b'{' => depth += 1,
                b'}' => {
                    depth -= 1;
                    if depth == 0 {
                        self.i = j + 1;
                        return std::str::from_utf8(&self.s[start..self.i]).ok();
                    }
                }
                _ => {}
            }
            j += 1;
        }
        None
    }

    fn eat(&mut self, c: u8) -> bool {
        self.space();
        if self.i >= self.s.len() || self.s[self.i] != c {
            return false;
        }
        self.i += 1;
        true
    }

    /// A tool's name: letters, digits, `_`, `-` and `.`.
    fn name(&mut self) -> &'a str {
        self.space();
        let start = self.i;
        while self.i < self.s.len()
            && (self.s[self.i].is_ascii_alphanumeric()
                || matches!(self.s[self.i], b'_' | b'-' | b'.'))
        {
            self.i += 1;
        }
        std::str::from_utf8(&self.s[start..self.i]).unwrap_or("")
    }

    /// `key=` at the cursor, consumed; None and the cursor kept when the
    /// argument is positional.
    fn keyword(&mut self) -> Option<String> {
        self.space();
        let start = self.i;
        let mut j = self.i;
        while j < self.s.len()
            && (self.s[j].is_ascii_alphanumeric() || self.s[j] == b'_')
        {
            j += 1;
        }
        if j == start || self.s[start].is_ascii_digit() {
            return None;
        }
        let mut k = j;
        while k < self.s.len() && is_space_byte(self.s[k]) {
            k += 1;
        }
        if k >= self.s.len()
            || self.s[k] != b'='
            || (k + 1 < self.s.len() && self.s[k + 1] == b'=')
        {
            return None;
        }
        self.i = k + 1;
        Some(std::str::from_utf8(&self.s[start..j]).ok()?.to_string())
    }

    /// One argument's text up to the `,` or `)` that ends it outside strings
    /// and brackets.
    fn value(&mut self) -> Option<String> {
        self.space();
        let start = self.i;
        let mut depth: usize = 0;
        while self.i < self.s.len() {
            let c = self.s[self.i];
            match c {
                b'"' | b'\'' => {
                    self.i += 1;
                    while self.i < self.s.len() && self.s[self.i] != c {
                        self.i += if self.s[self.i] == b'\\' { 2 } else { 1 };
                    }
                    if self.i >= self.s.len() {
                        return None;
                    }
                }
                b'[' | b'(' | b'{' => depth += 1,
                b']' | b')' | b'}' => {
                    if depth == 0 {
                        return if c == b')' && self.i > start {
                            let text = std::str::from_utf8(&self.s[start..self.i]).ok()?;
                            Some(py_rstrip(text).to_string())
                        } else {
                            None
                        };
                    }
                    depth -= 1;
                }
                b',' if depth == 0 => {
                    return if self.i > start {
                        let text = std::str::from_utf8(&self.s[start..self.i]).ok()?;
                        Some(py_rstrip(text).to_string())
                    } else {
                        None
                    };
                }
                _ => {}
            }
            self.i += 1;
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reply_text;
    use crate::tool_parse;

    const TEST_TOOLS: &str = r#"[{"type":"function","function":{"name":"lookup","parameters":{"type":"object","properties":{"query":{"type":"string"},"limit":{"type":"integer"},"filters":{"type":"object"}}}}},
 {"type":"function","function":{"name":"web-search","parameters":{"type":"object","properties":{"q":{"type":"string"}}}}}]"#;

    fn tools() -> Vec<Value> {
        serde_json::from_str(TEST_TOOLS).expect("test tools")
    }

    /// Each call of the whole reply as `name arguments`, after the rewrite.
    fn whole(text: &str, tools: &[Value]) -> Vec<String> {
        let rewritten = dsml(text, tools, true);
        let r = tool_parse::parse(&rewritten, tools, None);
        let mut out = Vec::new();
        for c in r.calls.unwrap_or_default() {
            let f = c.get("function").unwrap();
            out.push(format!(
                "{} {}",
                f.get("name").and_then(Value::as_str).unwrap_or(""),
                f.get("arguments").and_then(Value::as_str).unwrap_or("")
            ));
        }
        out
    }

    /// Upstream: `tool_lfm2.zig:479  test "tool_lfm2: a block of one call is
    /// the call, and no content is left"`.
    #[test]
    fn a_block_of_one_call_is_the_call_and_no_content_is_left() {
        let tools = tools();
        let reply = "<|tool_call_start|>[lookup(query=\"fast\", limit=4)]<|tool_call_end|>";
        let rewritten = dsml(reply, &tools, true);
        let r = tool_parse::parse(&rewritten, &tools, None);
        assert_eq!(r.content, "");
        let calls = r.calls.expect("calls");
        assert_eq!(calls.len(), 1);
        let function = calls[0].get("function").unwrap();
        assert_eq!(function.get("name").unwrap().as_str(), Some("lookup"));
        assert_eq!(
            function.get("arguments").unwrap().as_str(),
            Some("{\"query\":\"fast\",\"limit\":4}")
        );
        assert_eq!(reply_text::hide_tool_calls(reply, false), "");
        assert_eq!(reply_text::finished_prose(reply), "");
    }

    /// Upstream: `tool_lfm2.zig:497  test "tool_lfm2: positional and keyword
    /// arguments, nested values in either spelling, two calls in one list"`.
    #[test]
    fn positional_and_keyword_arguments_and_two_calls_in_one_list() {
        let tools = tools();
        let cases: [(&str, &[&str]); 6] = [
            (
                "[lookup(\"fast\", limit=4)]",
                &["lookup {\"query\":\"fast\",\"limit\":4}"],
            ),
            (
                "[lookup('fast', 4,)]",
                &["lookup {\"query\":\"fast\",\"limit\":4}"],
            ),
            (
                "[lookup(query='a, b)', filters={'tags': [1, True, None], 'next': {'y': (False,)}})]",
                &["lookup {\"query\":\"a, b)\",\"filters\":{\"tags\":[1,true,null],\"next\":{\"y\":[false]}}}"],
            ),
            (
                "[lookup(filters={\"tags\": [1.5, true, null], \"next\": {\"y\": []}})]",
                &["lookup {\"filters\":{\"tags\":[1.5,true,null],\"next\":{\"y\":[]}}}"],
            ),
            (
                "[lookup(query=\"say \\\"hi\\\"\"), web-search(q=\"zig\")]",
                &[
                    "lookup {\"query\":\"say \\\"hi\\\"\"}",
                    "web-search {\"q\":\"zig\"}",
                ],
            ),
            (" [ Lookup ( ) ] ", &["lookup {}"]),
        ];
        for (body, want) in cases {
            let reply = format!("{OPEN}{body}{CLOSE}");
            let got = whole(&reply, &tools);
            assert_eq!(got.len(), want.len(), "{body}");
            for (w, g) in want.iter().zip(&got) {
                assert_eq!(w, g, "{body}");
            }
        }
    }

    /// Upstream: `tool_lfm2.zig:514  test "tool_lfm2: a block Python or the
    /// request would refuse stays text"`.
    #[test]
    fn a_block_python_or_the_request_would_refuse_stays_text() {
        let tools = tools();
        let bodies = [
            "[other(q=1)]",
            "[lookup(limit=4, \"fast\")]",
            "[lookup(\"a\", 1, {}, 2)]",
            "[lookup(query=\"a\", query=\"b\")]",
            "[lookup(query=fast)]",
            "[lookup(query=\"open)]",
            "lookup(query=\"x\")",
            "[lookup(query=\"x\")] trailing",
        ];
        for body in bodies {
            let text = format!("Hi {OPEN}{body}{CLOSE}");
            assert_eq!(dsml(&text, &tools, true), text, "{body}");
            let r = tool_parse::parse(&dsml(&text, &tools, true), &tools, None);
            assert!(r.calls.is_none(), "{body}");
            assert_eq!(r.content, text);
        }
        let mixed = format!("{OPEN}[other()]{CLOSE} and {OPEN}[lookup(4)]{CLOSE}");
        let r = tool_parse::parse(&dsml(&mixed, &tools, true), &tools, None);
        assert_eq!(
            r.content,
            format!("{OPEN}[other()]{CLOSE} and")
        );
        assert_eq!(r.calls.expect("one call").len(), 1);
    }

    /// Upstream: `tool_lfm2.zig:542  test "tool_lfm2: a block still being
    /// written is held back while streaming and stays text once the reply ends"`.
    #[test]
    fn a_block_still_being_written_is_held_back_and_stays_text_once_ended() {
        let tools = tools();
        let cut = "Checking. <|tool_call_start|>[lookup(query=\"fa";
        assert_eq!(dsml(cut, &tools, false), "Checking. ");
        assert_eq!(reply_text::hide_tool_calls(cut, false), "Checking. ");
        assert_eq!(dsml(cut, &tools, true), cut);
        let r = tool_parse::parse(&dsml(cut, &tools, true), &tools, None);
        assert!(r.calls.is_none());
        assert_eq!(r.content, cut);
        assert_eq!(reply_text::finished_prose(cut), cut);
    }

    /// Upstream: `tool_lfm2.zig:583  test "tool_lfm2: a value is read as the
    /// type the schema names"`.
    #[test]
    fn a_value_is_read_as_the_type_the_schema_names() {
        let tools: Vec<Value> = serde_json::from_str(
            r#"[{"type":"function","function":{"name":"typed","parameters":{"type":"object","properties":{
"s":{"type":"string"},"n":{"type":"integer"},"b":{"type":"boolean"},"r":{"type":"number"},"u":{"anyOf":[{"type":"string"},{"type":"integer"}]}}}}}]"#,
        )
        .unwrap();
        let cases = [
            ("[typed(s=123, n=4, b=True)]", "typed {\"s\":\"123\",\"n\":4,\"b\":true}"),
            ("[typed(s=True, n='4', b='true')]", "typed {\"s\":\"True\",\"n\":4,\"b\":true}"),
            ("[typed(n=4.0, b=1, r=2)]", "typed {\"n\":4,\"b\":true,\"r\":2}"),
            ("[typed(n=4.5, b=0, r='1.5')]", "typed {\"n\":4.5,\"b\":false,\"r\":1.5}"),
            ("[typed(s='12', u='7', n='x')]", "typed {\"s\":\"12\",\"u\":\"7\",\"n\":\"x\"}"),
        ];
        for (body, want) in cases {
            let reply = format!("{OPEN}{body}{CLOSE}");
            let got = whole(&reply, &tools);
            assert_eq!(got.len(), 1, "{body}");
            assert_eq!(got[0], want, "{body}");
        }
    }

    /// Upstream: `tool_lfm2.zig:608  test "tool_lfm2: a JSON list of calls is
    /// the same calls, with the schema's types"`.
    #[test]
    fn a_json_list_of_calls_is_the_same_calls_with_the_schemas_types() {
        let tools = tools();
        let cases: [(&str, &[&str]); 5] = [
            (
                "[{\"name\":\"lookup\",\"arguments\":{\"query\":\"x\",\"limit\":4}}]",
                &["lookup {\"query\":\"x\",\"limit\":4}"],
            ),
            (
                " [ {\"name\": \"Lookup\", \"parameters\": {\"query\": \"x\"}} , {\"name\": \"web-search\"} ] ",
                &["lookup {\"query\":\"x\"}", "web-search {}"],
            ),
            (
                "[{\"name\":\"lookup\",\"arguments\":\"{\\\"query\\\":\\\"a, b\\\",\\\"filters\\\":{\\\"t\\\":[1,null]}}\"}]",
                &["lookup {\"query\":\"a, b\",\"filters\":{\"t\":[1,null]}}"],
            ),
            (
                "[{\"name\":\"lookup\",\"arguments\":{\"query\":123,\"limit\":\"4\"}}]",
                &["lookup {\"query\":\"123\",\"limit\":4}"],
            ),
            (
                "[{\"name\":\"lookup\",\"arguments\":{\"limit\":4.0}},{\"name\":\"lookup\",\"arguments\":{\"limit\":true}}]",
                &["lookup {\"limit\":4}", "lookup {\"limit\":true}"],
            ),
        ];
        for (body, want) in cases {
            let reply = format!("{OPEN}{body}{CLOSE}");
            let got = whole(&reply, &tools);
            assert_eq!(got.len(), want.len(), "{body}");
            for (w, g) in want.iter().zip(&got) {
                assert_eq!(w, g, "{body}");
            }
        }
    }

    /// Upstream: `tool_lfm2.zig:631  test "tool_lfm2: a JSON block the request
    /// would refuse stays text"`.
    #[test]
    fn a_json_block_the_request_would_refuse_stays_text() {
        let tools = tools();
        let bodies = [
            "[{\"name\":\"other\",\"arguments\":{}}]",
            "[{\"name\":\"lookup\",\"arguments\":{}}, {\"name\":\"other\"}]",
            "[{\"arguments\":{\"query\":\"x\"}}]",
            "[{\"name\":4,\"arguments\":{}}]",
            "[{\"name\":\"lookup\",\"arguments\":[1]}]",
            "[{\"name\":\"lookup\",\"arguments\":\"not json\"}]",
            "[{\"name\":\"lookup\",\"arguments\":\"[1]\"}]",
            "[{\"name\":\"lookup\",\"arguments\":{\"query\":\"x\"}}",
            "[{\"name\":\"lookup\",\"arguments\":{\"query\":\"x\"}}] trailing",
            "[{\"name\":\"lookup\",\"arguments\":{\"query\":\"x\"}},]",
            "[{\"name\":\"lookup\"}, lookup()]",
            "{\"name\":\"lookup\",\"arguments\":{}}",
            "[]",
        ];
        for body in bodies {
            let text = format!("Hi {OPEN}{body}{CLOSE}");
            assert_eq!(dsml(&text, &tools, true), text, "{body}");
            let r = tool_parse::parse(&dsml(&text, &tools, true), &tools, None);
            assert!(r.calls.is_none(), "{body}");
        }
    }

    /// Upstream: `tool_lfm2.zig:659  test "tool_lfm2: a JSON block still being
    /// written is held back"` — the whole-reply DSLM rewrite and parse half.
    #[test]
    fn a_json_block_still_being_written_is_held_back() {
        let tools = tools();
        let cut = "Checking. <|tool_call_start|>[{\"name\":\"lookup\",\"arguments\":{\"query\":\"fa";
        assert_eq!(dsml(cut, &tools, false), "Checking. ");
        assert_eq!(reply_text::hide_tool_calls(cut, false), "Checking. ");
        let reply = "Checking. <|tool_call_start|>[{\"name\":\"lookup\",\"arguments\":{\"query\":\"fast\",\"limit\":\"4\"}},".to_string()
            + " {\"name\":\"web-search\",\"parameters\":{\"q\":\"zig\"}}]<|tool_call_end|>";
        let want = whole(&reply, &tools);
        assert_eq!(want.len(), 2);
        assert_eq!(want[0], "lookup {\"query\":\"fast\",\"limit\":4}");
    }

    /// Upstream: `tool_lfm2_stream_test.zig:28  test "tool_lfm2: each call of
    /// a list is sent as soon as it ends, in either spelling"` — the dsml
    /// streaming text half (the DSML Streamer deltas are another slice's gap).
    #[test]
    fn a_streaming_block_sends_early_calls_as_dsml() {
        let tools = tools();
        let python = format!(
            "Go. {OPEN}[lookup(query=\"fast\", limit=4), web-search(q=\"a)b\"), lookup()]{CLOSE}"
        );
        let first = python.find("4)").unwrap() + 2;
        assert!(!dsml(&python[..first - 1], &tools, false).contains("DSML"));
        assert!(dsml(&python[..first], &tools, false).contains("lookup"));
        let seen = dsml(&python, &tools, false);
        assert_eq!(seen.matches("DSML\u{ff5c}invoke name=").count(), 3);
    }
    /// The names a stream has sent once `reply[..n]` has arrived, and the
    /// arguments sent for each so far. Upstream: `sentBy`
    /// (tool_lfm2_stream_test.zig:17).
    fn sent_by(reply: &str, n: usize, tools: &[Value]) -> Vec<String> {
        let mut s = crate::tool_stream::Streamer::new(tools);
        let mut deltas = Vec::new();
        s.feed(&dsml(&reply[..n], tools, false), &mut deltas);
        let mut out: Vec<String> = Vec::new();
        for d in &deltas {
            for one in d["tool_calls"].as_array().into_iter().flatten() {
                let f = &one["function"];
                if let Some(name) = f.get("name").and_then(Value::as_str) {
                    out.push(name.to_string());
                } else {
                    let last = out.last_mut().expect("arguments follow a header");
                    last.push_str(f["arguments"].as_str().unwrap_or(""));
                }
            }
        }
        out
    }

    fn byte_boundaries(s: &str) -> Vec<usize> {
        let mut v: Vec<usize> = s.char_indices().map(|(i, c)| i + c.len_utf8()).collect();
        v.insert(0, 0);
        v
    }

    /// Each call a stream sends when `reply` arrives one more character at a
    /// time, as `name arguments`. Upstream: `streamed`
    /// (tool_lfm2.zig:583).
    fn streamed_lfm(reply: &str, tools: &[Value]) -> Vec<String> {
        let mut s = crate::tool_stream::Streamer::new(tools);
        let mut deltas = Vec::new();
        let ends = byte_boundaries(reply);
        for (idx, &n) in ends.iter().enumerate().skip(1) {
            let finished = idx + 1 == ends.len();
            s.feed(&dsml(&reply[..n], tools, finished), &mut deltas);
        }
        let mut names: Vec<String> = Vec::new();
        let mut args: Vec<String> = Vec::new();
        for d in &deltas {
            for one in d["tool_calls"].as_array().into_iter().flatten() {
                let index = one["index"].as_i64().unwrap_or(-1) as usize;
                let f = &one["function"];
                if let Some(name) = f.get("name").and_then(Value::as_str) {
                    assert_eq!(names.len(), index);
                    names.push(name.to_string());
                    args.push(String::new());
                }
                args[index].push_str(f["arguments"].as_str().unwrap_or(""));
            }
        }
        names
            .into_iter()
            .zip(args)
            .map(|(n, a)| format!("{n} {a}"))
            .collect()
    }

    /// Upstream: `tool_lfm2_stream_test.zig:31  test "tool_lfm2: each call of
    /// a list is sent as soon as it ends, in either spelling"`.
    #[test]
    fn each_call_of_a_list_is_sent_as_soon_as_it_ends_in_either_spelling() {
        let tools = tools();
        let python = format!(
            "Go. {OPEN}[lookup(query=\"fast\", limit=4), web-search(q=\"a)b\"), lookup()]{CLOSE}"
        );
        let first = python.find("4)").unwrap() + 2;
        let second = python.find("b\")").unwrap() + 3;
        assert_eq!(sent_by(&python, first - 1, &tools).len(), 0);
        assert_eq!(sent_by(&python, first, &tools).len(), 1);
        assert_eq!(sent_by(&python, second - 1, &tools).len(), 1);
        let two = sent_by(&python, second, &tools);
        assert_eq!(two.len(), 2);
        assert_eq!(two[0], "lookup{\"query\":\"fast\",\"limit\":4}");
        assert_eq!(two[1], "web-search{\"q\":\"a)b\"}");
        let listed = "[{\"name\":\"lookup\",\"arguments\":{\"limit\":\"4\"}}, {\"name\":\"web-search\",\"arguments\":{\"q\":\"{x}\"}}]";
        let json_reply = format!("{OPEN}{listed}{CLOSE}");
        let done = json_reply.find("}}").unwrap() + 2;
        assert_eq!(sent_by(&json_reply, done - 1, &tools).len(), 0);
        let one = sent_by(&json_reply, done, &tools);
        assert_eq!(one.len(), 1);
        assert_eq!(one[0], "lookup{\"limit\":4}");
        assert_eq!(sent_by(&json_reply, json_reply.len(), &tools).len(), 2);
    }

    /// Upstream: `tool_lfm2_stream_test.zig:58  test "tool_lfm2: a block that
    /// is not a list of calls shows no markup, and streams no call when its
    /// first is bad"`.
    #[test]
    fn a_block_that_is_not_a_list_of_calls_shows_no_markup_and_streams_no_call_when_first_is_bad() {
        let tools = tools();
        let bodies = [
            "[other(), lookup(query=\"x\")]",
            "[lookup(limit=4, \"x\"), lookup()]",
            "[{\"name\":\"other\"}, {\"name\":\"lookup\"}]",
            "[\u{b}{\"name\":\"lookup\"}]",
            "[lookup(query=\"a\u{ff5c}DSML\u{ff5c}\"), lookup()]",
        ];
        for body in bodies {
            let reply = format!("Hi {OPEN}{body}{CLOSE}");
            for n in byte_boundaries(&reply).into_iter().skip(1) {
                assert_eq!(sent_by(&reply, n, &tools).len(), 0, "{body}");
            }
            assert_eq!(dsml(&reply, &tools, true), reply, "{body}");
            let r = tool_parse::parse(&dsml(&reply, &tools, true), &tools, None);
            assert!(r.calls.is_none(), "{body}");
        }
    }

    /// Upstream: `tool_lfm2_stream_test.zig:79  test "tool_lfm2: what follows
    /// a sent call and is not a call is dropped from the stream, and the whole
    /// reply stays text"`.
    #[test]
    fn what_follows_a_sent_call_and_is_not_a_call_is_dropped_from_the_stream() {
        let tools = tools();
        let bodies = [
            "[lookup(query=\"x\"), other()] ok",
            "[lookup(query=\"x\")] trailing",
            "[lookup(query=\"x\"), lookup(1 2)]",
        ];
        for body in bodies {
            let reply = format!("Hi {OPEN}{body}{CLOSE} after");
            let mut last = String::new();
            let start = reply.find(')').unwrap() + 1;
            for n in byte_boundaries(&reply).into_iter().filter(|&n| n >= start) {
                let seen = dsml(&reply[..n], &tools, false);
                assert!(!seen.contains("other") && !seen.contains("trailing"), "{body}");
                assert!(seen.starts_with(&last), "{body}");
                assert_eq!(sent_by(&reply, n, &tools).len(), 1, "{body}");
                last = seen;
            }
            assert_eq!(dsml(&reply, &tools, true), reply, "{body}");
        }
    }

    /// Upstream: `tool_lfm2_stream_test.zig:99  test "tool_lfm2: a nearer
    /// opener owns the closer, so a junk opener ahead of it loses nothing"`.
    #[test]
    fn a_nearer_opener_owns_the_closer_so_a_junk_opener_ahead_of_it_loses_nothing() {
        let tools = tools();
        let reply = format!(
            "Go {OPEN}oops {OPEN}[lookup(query=\"x\")]{CLOSE}"
        );
        let parsed = tool_parse::parse(&dsml(&reply, &tools, true), &tools, None);
        let calls = parsed.calls.expect("one call");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0]["function"]["name"], "lookup");
        let sent = sent_by(&reply, reply.len(), &tools);
        assert_eq!(sent.len(), 1);
        assert_eq!(sent[0], "lookup{\"query\":\"x\"}");
    }

    /// Upstream: `tool_lfm2.zig:600  test "tool_lfm2: the calls a stream sends
    /// at every byte boundary are the whole reply's calls"`.
    #[test]
    fn the_calls_a_stream_sends_at_every_byte_boundary_are_the_whole_replys_calls() {
        let tools = tools();
        let reply = format!(
            "Checking. {OPEN}[lookup(query=\"fast\", limit=4), web-search('zig')]{CLOSE} then {OPEN}[lookup(filters={{\"a\": [True, None]}})]{CLOSE} and {OPEN}[{{\"name\":\"lookup\",\"arguments\":{{\"limit\":\"2\"}}}}, {{\"name\":\"web-search\"}}]{CLOSE} last {OPEN}[lookup(query=\"a\"), web-search(q=\"b\"), lookup(4)]{CLOSE}"
        );
        let want = whole(&reply, &tools);
        assert_eq!(want.len(), 8);
        let got = streamed_lfm(&reply, &tools);
        assert_eq!(got.len(), want.len());
        assert_eq!(got, want);
    }

}
